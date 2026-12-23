"""The voice venv: where speech packages live, and the job that builds it.

Speech packages install into ``~/.chaosengine/voice-venv``, never into the
backend's own environment or the extras overlay: mlx-audio, misaki and spaCy
pull versions of transformers / numpy / mlx that must not shadow the app's
(FU-098). The venv is created from the Python the backend runs on, so it works
the same on macOS, Windows and Linux without a system Python.

Two lanes:

* ``mlx`` (Apple Silicon): Parakeet and Whisper on MLX for speech-to-text,
  Kokoro through mlx-audio for speech.
* ``portable`` (Windows, Linux, Intel Macs): faster-whisper (CUDA when an
  NVIDIA GPU and its libraries are present, CPU otherwise) and kokoro-onnx.

The Kokoro quick voices are an add-on (D-75), ticked by default in the install
form: the install downloads their files only when ``"kokoro"`` is among the
extras, and ``installed_extras`` reports Kokoro from its files on disk.

``CHAOSENGINE_VOICE_LANE=portable`` forces the portable lane on a Mac, which is
how it gets tested there.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend_service.helpers.pack_install_job import PackInstallJob

# CHAOSENGINE_VOICE_VENV relocates it (tests, and trying the portable lane on a Mac).
VOICE_VENV_DIR = Path(os.environ.get("CHAOSENGINE_VOICE_VENV") or Path.home() / ".chaosengine" / "voice-venv")
VOICE_DATA_DIR = Path.home() / ".chaosengine" / "voice"
_MARKER = VOICE_VENV_DIR / "chaosengine-voice.json"
_SCHEMA = 1

KOKORO_MLX_REPO = "prince-canuma/Kokoro-82M"

# Silero VAD (MIT, 2 MB) for conversation mode's turn-taking.
VAD_REPO = "onnx-community/silero-vad"
VAD_REVISION = "e71cae966052b992a7eca6b17738916ce0eca4ec"
VAD_FILE = "onnx/model.onnx"

# Speaker labels (diarization) through sherpa-onnx: pyannote segmentation 3.0
# (MIT, 6 MB) finds who-speaks-when, 3D-Speaker CAM++ (Apache-2.0, 30 MB)
# tells the voices apart. ONNX on every platform.
DIARIZE_FILES = {
    "segmentation": (
        "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
        "9403a6902bb58e3d5ae8c7e77c3422de279db2e0",
        "model.onnx",
    ),
    "embedding": (
        "csukuangfj/speaker-embedding-models",
        "0743f301363dec56491a490f6d6cbc9d67f9a3bf",
        "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
    ),
}

# PyTorch 2.16 (2026-12-17) removed ``torch.jit.script``: AudioSeal cannot be imported and spaCy cannot start its English
# pipeline, so cloned voices and the English quick voices fail while the plain imports still pass. The upstream-pins
# guide says when this can go. ``torch_too_new`` finds a pack that has it, ``packages_for`` puts it back.
_TORCH_BELOW = (2, 16)
_TORCH_CAP = "torch<{}.{}".format(*_TORCH_BELOW)

# Hidden watermark for cloned-voice output (D-47): Meta's AudioSeal, code and weights MIT
# (checked 2026-11-07: PyPI classifier and README "full MIT license (including the license for the
# model weights)", Hub card licence mit, not gated). Installed into the voice venv on demand, the
# first time a cloning model is downloaded; never part of the base pack.
WATERMARK_PACKAGES = ["audioseal==0.2.1", "omegaconf>=2.3,<2.4", "einops>=0.8,<0.9", _TORCH_CAP]
# Both switches as in ``voice_worker_watermark``: they must be set before AudioSeal is imported.
_WATERMARK_CHECK = "import os; os.environ.update(NO_TORCH_COMPILE='1', TORCHDYNAMO_DISABLE='1'); import audioseal.loader"
WATERMARK_REPO = "facebook/audioseal"
WATERMARK_REVISION = "3c19eba53390776cf2cc9ed5f6c9ac67ce72ecba"
WATERMARK_FILES = {"generator": "generator_base.pth", "detector": "detector_base.pth"}

# What this version of the pack provides; an older pack lacks some and the
# Models page offers an update. "speech-wave2": mlx-audio 0.6.4, the version the
# VoxCPM2, Chatterbox and Orpheus loaders were checked against (D-70). "cohere-asr": mlx-audio 0.6.10, the first this
# app uses that loads Cohere Transcribe 2 (checked in the wheel, not yet run on a Mac).
FEATURES = ["vad", "speakers", "speech-wave2", "cohere-asr"]
# Features that only mean something on some lanes; a pack on another lane is not asked to update for them.
_LANE_FEATURES = {"speech-wave2": ("mlx",), "cohere-asr": ("mlx",)}

# spaCy's small English model: misaki's English front-end downloads it at
# first use otherwise, through pip, which a packaged app cannot rely on.
_EN_CORE_WEB_SM = (
    "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
)

# Versions checked together on an M4 Max (2026-10-26); bump deliberately.
_MLX_PACKAGES = [
    "mlx-audio>=0.6.10,<0.7",
    "misaki[en]>=0.9.4,<0.10",
    "parakeet-mlx>=0.5.3,<0.6",
    "mlx-whisper>=0.4.3,<0.5",
    "av>=13",
    "onnxruntime>=1.20",
    "sherpa-onnx>=2.0.1,<2.1",
    _EN_CORE_WEB_SM,
    _TORCH_CAP,
    "mlx<0.33",  # a precaution: mlx-audio allows 0.33 (2026-12-18), which nobody has run with this pack
]
_PORTABLE_PACKAGES = [
    "faster-whisper>=1.2.1,<1.3",
    "kokoro-onnx>=0.6.1,<0.7",
    "av>=13",
    "onnxruntime>=1.20",
    "sherpa-onnx>=2.0.1,<2.1",
]
# ctranslate2 4.x runs on CUDA 12 with cuDNN 9; pip ships both libraries.
_CUDA_PACKAGES = ["nvidia-cublas-cu12", "nvidia-cudnn-cu12>=9,<10"]

# Optional extras: name -> (lanes it applies to, packages, label). "speech-gpu" installs with its own commands
# (``speech_gpu_commands``), so its package list here is empty.
# "kokoro" has no packages either: its files are a download (the MLX repo, or the kokoro-onnx files), and its
# installed state is those files on disk (``kokoro_installed``), not the marker, so packs from before D-75 count it.
EXTRAS: dict[str, tuple[tuple[str, ...], list[str], str]] = {
    "kokoro": (("mlx", "portable"), [], "Kokoro quick voices"),
    "chinese": (("mlx",), ["misaki[zh]>=0.9.4,<0.10"], "Mandarin Chinese voices"),
    "speech-gpu": (("portable",), [], "More speech models on the NVIDIA GPU (Qwen3-TTS, Chatterbox, VoxCPM2, Orpheus)"),
    # Installs with its own commands (``voice_env_asr.stt_gpu_commands``).
    "stt-gpu": (("portable",), [], "More speech-to-text models on the NVIDIA GPU (Qwen3-ASR, Parakeet, Nemotron, Cohere, Granite)"),
}

# Speech GPU add-on (D-70 Phase 6, FU-149). NOT VERIFIED: written on a Mac; the RTX 4090 session runs it
# (ProjectHub progress/plans/rtx4090-test.md section 2). The two model packages go in with --no-deps: chatterbox-tts pins torch 2.6,
# transformers 5.2, gradio and numpy<2, and voxcpm pulls gradio, funasr, modelscope, datasets and matplotlib, none of
# which inference needs. What their model code imports is listed by hand instead, every licence checked (MIT,
# Apache-2.0, BSD, ISC). Left out on purpose: pykakasi (GPL-3.0; Chatterbox uses it for Japanese readings, so fugashi + unidic-lite
# stand in for it, see voice_ja.py) and the onnxruntime-gpu build (the SNAC decoder for Orpheus is small and runs on
# the CPU onnxruntime the pack already has). torch 2.9 with CUDA 12.8 wheels covers the RTX 40 and 50 series.
SPEECH_GPU_TORCH = ["torch==2.9.1", "torchaudio==2.9.1"]
SPEECH_GPU_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
SPEECH_GPU_PACKAGES = [
    "transformers==5.2.0",
    "diffusers==0.29.0",
    "safetensors==0.5.3",
    "librosa==0.11.0",
    "conformer==0.3.2",
    "s3tokenizer==0.3.0",
    "resemble-perth==1.0.1",
    "pyloudnorm==0.2.0",
    "omegaconf>=2.3,<2.4",
    "spacy-pkuseg==1.0.2",
    "einops>=0.8,<0.9",
    "inflect>=7.6,<8",
    "addict==2.4.0",
    "wetext==0.2.1",
    # wetext needs kaldifst (any version); 1.9.1 (2026-11-19) has no Windows wheel and fails to build from source
    # there, so a new install of the add-on stopped on Windows. 1.9.0 has wheels for Windows and Linux x86_64.
    "kaldifst==1.9.0",
    "soundfile>=0.13,<0.15",
    "torchcodec==0.8.1",
    "fugashi==1.5.2",  # Japanese readings for Chatterbox (backend_service/voice_ja.py), instead of GPL pykakasi
    "unidic-lite==1.0.8",
    "pydantic>=2,<3",
]
# chatterbox-tts: PyPI's newest (0.1.7) only knows the v2 Multilingual model; V3 (`from_local(..., t3_model="v3")`,
# weights `t3_mtl23ls_v3.safetensors`) is only in the upstream repository, from commit 65b1843 (2026-06-10). Pinned to
# a source archive of the commit the RTX 4090 run tested (same 0.1.7 version string, MIT). Move back to a PyPI pin
# once a release carries V3.
CHATTERBOX_REF = "ab55923c27757c90cfcc407baa57dc25a7d25217"
CHATTERBOX_PACKAGE = f"chatterbox-tts @ https://github.com/resemble-ai/chatterbox/archive/{CHATTERBOX_REF}.zip"
# Qwen3-TTS (``qwen-tts`` 0.1.1, Apache-2.0) pins transformers 4.57.3 and cannot run on the 5.2 that Chatterbox pins
# (RTX 4090 run: on 5.2 it loads and then speaks hum; its prefill and rope bookkeeping rely on 4.x generation
# internals). So its packages go into their own folder inside the voice venv (``--no-deps``; torch, librosa,
# soundfile, onnxruntime, einops and the rest come from the venv) and the Qwen worker puts that folder first on
# PYTHONPATH (``qwen_worker_env``). huggingface-hub 0.36 is what transformers 4.57 accepts (the venv has 1.x);
# accelerate loads the model straight onto the GPU; ``sox`` (BSD-3-Clause, pure Python) is imported by
# qwen-tts and never run. All Apache-2.0 except sox.
QWEN_TTS_SITE_PACKAGES = [
    "transformers==4.57.3", "huggingface-hub==0.36.0", "accelerate==1.12.0", "qwen-tts==0.1.1", "sox==1.5.0",
]
_QWEN_SITE_CHECK = (
    "import sys; sys.path.insert(0, {site!r}); import transformers, qwen_tts; "
    "assert transformers.__version__ == '4.57.3', transformers.__version__; print('qwen ok')"
)
SPEECH_GPU_NO_DEPS = [CHATTERBOX_PACKAGE, "voxcpm==2.0.3"]
_SPEECH_GPU_CHECK = (
    # One import per listed family: Chatterbox-Turbo, Chatterbox V3 with its Japanese stand-in, VoxCPM2 (the class
    # the worker loads), the PerTh watermark both Chatterbox models add, and onnxruntime for Orpheus's SNAC decoder.
    "import torch, chatterbox.tts_turbo, chatterbox.mtl_tts, perth, fugashi, unidic_lite, onnxruntime; "
    "from voxcpm import VoxCPM; "
    "assert torch.cuda.is_available(), 'PyTorch cannot see the NVIDIA GPU'; print('speech gpu ok')"
)


def speech_gpu_supported() -> tuple[bool, str]:
    """Whether the speech GPU add-on can install here, and why not."""
    if lane() != "portable":
        return False, "The speech GPU add-on is for Windows and Linux; on a Mac these models run on MLX."
    if not has_nvidia_gpu():
        return False, "The speech GPU add-on needs an NVIDIA GPU (nvidia-smi was not found)."
    if platform.machine().lower() in ("aarch64", "arm64"):
        return False, "The speech GPU add-on is not checked on Linux ARM64 yet."
    return True, ""


def speech_gpu_commands(python: str) -> list[list[str]]:
    """The add-on's install commands, in order, then an import check that also asks PyTorch for the GPU."""
    pip = [python, "-m", "pip", "install"]
    return [
        [*pip, *SPEECH_GPU_TORCH, "--index-url", SPEECH_GPU_TORCH_INDEX],
        [*pip, *SPEECH_GPU_PACKAGES],
        # --force-reinstall: the pinned chatterbox archive reports the same version (0.1.7) as the PyPI wheel an earlier
        # install left behind, and pip keeps the installed copy of an equal version without it (RTX 4090 run).
        [*pip, "--no-deps", "--force-reinstall", *SPEECH_GPU_NO_DEPS],
        [*pip, "--target", str(qwen_site_dir()), "--no-deps", "--upgrade", *QWEN_TTS_SITE_PACKAGES],
        [python, "-I", "-c", _SPEECH_GPU_CHECK],
        [python, "-I", "-c", _QWEN_SITE_CHECK.format(site=str(qwen_site_dir()))],
    ]


def qwen_site_dir() -> Path:
    """Where the Qwen3-TTS packages live: inside the voice venv, so removing the venv or the add-on removes them."""
    return VOICE_VENV_DIR / "qwen-site"


def qwen_worker_env() -> dict[str, str]:
    """Environment of the Qwen3-TTS worker: its own transformers first on the import path."""
    # Never the backend's own PYTHONPATH: it points at the app's packages (another torch and transformers), which
    # ``worker_env`` removes on purpose.
    return {"PYTHONPATH": str(qwen_site_dir()), "HF_HUB_OFFLINE": "1"}


def speech_gpu_installed() -> bool:
    return is_installed() and "speech-gpu" in installed_extras()


def speech_lanes() -> list[str]:
    """Catalog lanes that run here: ``mlx`` on Apple Silicon, ``cuda`` with the speech GPU add-on and its GPU."""
    if lane() == "mlx":
        return ["mlx"]
    return ["cuda"] if speech_gpu_installed() and speech_gpu_supported()[0] else []

_VERIFY_IMPORTS = {
    "mlx": [
        "av", "numpy", "mlx_audio", "misaki.en", "parakeet_mlx", "mlx_whisper", "en_core_web_sm",
        "onnxruntime", "sherpa_onnx",
    ],
    "portable": ["av", "numpy", "faster_whisper", "kokoro_onnx", "onnxruntime", "sherpa_onnx"],
}
# What only a call shows: the English front-end of the quick voices starts spaCy, which imports PyTorch then.
_VERIFY_CALLS = {"mlx": "import spacy; spacy.blank('en'); "}


def lane() -> str:
    forced = os.environ.get("CHAOSENGINE_VOICE_LANE", "").strip().lower()
    if forced in ("mlx", "portable"):
        return forced
    if platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64"):
        return "mlx"
    return "portable"


def _base_python() -> str:
    """The interpreter the voice venv is built from.

    A venv points at its base interpreter. The packaged app's Python lives in
    the unpacked runtime, whose folder changes with every app version, so a
    venv built on it would break at the next update. That interpreter is
    relocatable (about 55 MB), so it is copied to a stable folder first: once,
    under a file lock that also holds between two copies of the app and that
    the system lets go of when a process dies. The rename comes last, so a copy
    cut short is never used and the next caller makes it again.
    """
    base = Path(sys.base_prefix)
    if "chaosengine-embedded-runtime" not in str(base):
        return sys.executable
    version = ".".join(map(str, sys.version_info[:3]))
    stable = Path.home() / ".chaosengine" / "voice-python" / version
    if not stable.exists():
        from filelock import FileLock

        stable.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(stable.with_name(stable.name + ".lock")):
            if not stable.exists():  # another caller may have made it meanwhile
                partial = stable.with_name(stable.name + ".partial")
                shutil.rmtree(partial, ignore_errors=True)
                shutil.copytree(base, partial, symlinks=True)
                partial.rename(stable)
    for candidate in (stable / "bin" / "python3", stable / "python.exe"):
        if candidate.exists():
            return str(candidate)
    raise RuntimeError(f"No Python interpreter found in {stable}.")


def _is_windows() -> bool:
    return os.name == "nt"


def venv_python() -> Path:
    if _is_windows():
        return VOICE_VENV_DIR / "Scripts" / "python.exe"
    return VOICE_VENV_DIR / "bin" / "python"


def has_nvidia_gpu() -> bool:
    if platform.system() == "Darwin":
        return False
    return shutil.which("nvidia-smi") is not None


def voice_uses_cuda() -> bool:
    """Whether the portable lane runs speech on the GPU.

    PyPI's aarch64 CTranslate2 wheel has no CUDA, so on Linux ARM64 (DGX Spark)
    faster-whisper runs on the CPU and the CUDA 12 libraries would be dead weight.
    """
    return has_nvidia_gpu() and platform.machine().lower() not in ("aarch64", "arm64")


def packages_for(lane_name: str, extras: list[str] | None = None) -> list[str]:
    specs = list(_MLX_PACKAGES if lane_name == "mlx" else _PORTABLE_PACKAGES)
    if lane_name == "portable" and voice_uses_cuda():
        specs += _CUDA_PACKAGES
    for name in extras or []:
        lanes, extra_specs, _label = EXTRAS[name]
        if lane_name in lanes:
            specs += extra_specs
    return specs


def read_marker() -> dict[str, Any] | None:
    try:
        data = json.loads(_MARKER.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def is_installed() -> bool:
    marker = read_marker()
    return bool(
        marker
        and marker.get("schema") == _SCHEMA
        and marker.get("lane") == lane()
        and venv_python().exists()
    )


def installed_extras() -> list[str]:
    marker = read_marker() or {}
    names = [name for name in marker.get("extras", []) if name in EXTRAS and name != "kokoro"]
    return ["kokoro", *names] if kokoro_installed() else names


def kokoro_installed() -> bool:
    """The Kokoro quick voices' files are on disk for this lane (D-75: an add-on, left out or removed at will)."""
    return tts_data_installed()


def kokoro_onnx_dir() -> Path:
    return VOICE_DATA_DIR / "kokoro"


def tts_source() -> tuple[str, str]:
    """(engine, source) the worker loads Kokoro from on this lane."""
    if lane() == "mlx":
        return "mlx-audio", KOKORO_MLX_REPO
    return "kokoro-onnx", str(kokoro_onnx_dir())


def tts_library_folders() -> dict[str, str]:
    """{repo: snapshot folder} for the Kokoro MLX repo when it sits in a library folder the user added, else {}.

    mlx-audio picks the model type from the repo id, so the worker still gets the id and is pointed at this folder
    instead of downloading the repo again into the main cache (B1457).
    """
    if lane() != "mlx":
        return {}
    from backend_service.helpers.hf_cache_paths import (  # noqa: PLC0415
        _hf_hub_cache_root, _hf_repo_cache_dir, _hf_repo_snapshot_dir,
    )

    if _hf_repo_cache_dir(KOKORO_MLX_REPO).parent == _hf_hub_cache_root():
        return {}
    snapshot = _hf_repo_snapshot_dir(KOKORO_MLX_REPO)
    return {KOKORO_MLX_REPO: str(snapshot)} if snapshot is not None else {}


def vad_model_path() -> Path | None:
    """The Silero VAD file in the Hugging Face cache, if downloaded."""
    from backend_service.helpers.hf_cache_paths import _hf_repo_cache_dir

    path = _hf_repo_cache_dir(VAD_REPO) / "snapshots" / VAD_REVISION / VAD_FILE
    return path if path.is_file() else None


def vad_installed() -> bool:
    """Conversation mode needs onnxruntime (voice packs from before it lack
    it; the marker records it) and the Silero model file."""
    marker = read_marker() or {}
    return is_installed() and "vad" in marker.get("features", []) and vad_model_path() is not None


def diarize_model_paths() -> dict[str, Path] | None:
    """The speaker-label model files in the Hugging Face cache, if downloaded."""
    from backend_service.helpers.hf_cache_paths import _hf_repo_cache_dir

    paths = {
        role: _hf_repo_cache_dir(repo) / "snapshots" / revision / filename
        for role, (repo, revision, filename) in DIARIZE_FILES.items()
    }
    return paths if all(p.is_file() for p in paths.values()) else None


def diarize_installed() -> bool:
    marker = read_marker() or {}
    return is_installed() and "speakers" in marker.get("features", []) and diarize_model_paths() is not None


def missing_features() -> list[str]:
    """Features this pack version provides that the installed pack lacks."""
    if not is_installed():
        return []
    have = set((read_marker() or {}).get("features", []))
    here = lane()
    return [name for name in FEATURES if name not in have and here in _LANE_FEATURES.get(name, (here,))]


def torch_too_new() -> str | None:
    """The version of the PyTorch in the pack when it is one the pack cannot use (``_TORCH_BELOW``), else None. Read
    from the folder on disk. Macs only: elsewhere PyTorch comes with the GPU add-ons, which pin it."""
    if lane() != "mlx" or not is_installed():
        return None
    for folder in VOICE_VENV_DIR.glob("lib/python3*/site-packages/torch-*.dist-info"):
        version = folder.name.removeprefix("torch-").removesuffix(".dist-info")
        numbers = re.match(r"(\d+)\.(\d+)", version)
        if numbers and (int(numbers[1]), int(numbers[2])) >= _TORCH_BELOW:
            return version
    return None


def pack_problem() -> str | None:
    """What is wrong with the installed pack, in plain words, when an update puts it right; else None."""
    version = torch_too_new()
    if version is None:
        return None
    return (f"The voice runtime has PyTorch {version}, which the English quick voices and cloned voices cannot use. "
            "A voice runtime update puts this right. Update it from Voice > Models.")


def watermark_model_paths() -> dict[str, Path] | None:
    """The pinned AudioSeal generator and detector in the Hugging Face cache, if downloaded."""
    from backend_service.helpers.hf_cache_paths import _hf_repo_cache_dir

    base = _hf_repo_cache_dir(WATERMARK_REPO) / "snapshots" / WATERMARK_REVISION
    paths = {role: base / name for role, name in WATERMARK_FILES.items()}
    return paths if all(p.is_file() for p in paths.values()) else None


def _watermark_package_present() -> bool:
    """The pinned AudioSeal is in the venv (checked on disk, so an install by any route counts)."""
    version = WATERMARK_PACKAGES[0].split("==")[1]
    patterns = (f"lib/python3*/site-packages/audioseal-{version}.dist-info", f"Lib/site-packages/audioseal-{version}.dist-info")
    return any(any(VOICE_VENV_DIR.glob(pattern)) for pattern in patterns)


def watermark_installed() -> bool:
    return is_installed() and _watermark_package_present() and watermark_model_paths() is not None


def install_watermark(cancel: Any = None) -> None:
    """Install AudioSeal into the voice venv and fetch its pinned weights; records it in the marker.

    Blocking (a few minutes on a slow line); called from the cloning model download thread. ``cancel`` is an
    optional ``threading.Event``: when set, the pip step is stopped and ``InterruptedError`` is raised.
    """
    # Two cloning models downloaded at once both install AudioSeal; on Windows the second pip then fails on a file the
    # first holds open (WinError 32, RTX 4090 run 2026-11-20). One install at a time; the second finds it present.
    with _WATERMARK_LOCK:
        _install_watermark(cancel)


_WATERMARK_LOCK = threading.Lock()


def _watermark_command(arguments: list[str], cancel: Any) -> None:
    process = subprocess.Popen(
        [str(venv_python()), *arguments],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        env=worker_env(),
    )
    # Wait in short steps so Cancel can stop it; the output is read after it exits (it is quiet).
    while True:
        try:
            output, _ = process.communicate(timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            if cancel is not None and cancel.is_set():
                process.terminate()
                try:
                    process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                raise InterruptedError("cancelled") from None
    if process.returncode != 0:
        raise RuntimeError(f"Installing the watermark component failed: {(output or '')[-800:]}")


def _stop_worker_with_old_packages(cancel: threading.Event | None) -> None:
    """A running speech worker keeps the packages it has imported: it would go on failing after an update. A request it
    is answering is finished first, up to many minutes for a long transcript, so Cancel ends the wait (the worker is
    still ended once it is free)."""
    from backend_service import voice_client  # noqa: PLC0415 - it imports this module

    stop = threading.Thread(target=voice_client.stop_speech_worker, daemon=True)
    stop.start()
    while stop.is_alive():
        stop.join(0.5)
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Install cancelled.")


def _install_watermark(cancel: Any) -> None:
    if not is_installed():
        raise RuntimeError("The voice runtime is not installed. Install it from Voice > Models.")
    replaces_torch = torch_too_new() is not None  # the cap in WATERMARK_PACKAGES makes pip put an older one in
    if replaces_torch or not _watermark_package_present():
        _watermark_command(["-m", "pip", "install", "--quiet", *WATERMARK_PACKAGES], cancel)
    _watermark_command(["-I", "-c", _WATERMARK_CHECK], cancel)
    if replaces_torch:
        _stop_worker_with_old_packages(cancel)
    from huggingface_hub import hf_hub_download

    for name in WATERMARK_FILES.values():
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cancelled")
        hf_hub_download(WATERMARK_REPO, name, revision=WATERMARK_REVISION)
    marker = read_marker() or {}
    marker["watermark"] = WATERMARK_PACKAGES[0]
    _MARKER.write_text(json.dumps(marker), encoding="utf-8")


def tts_data_installed() -> bool:
    if lane() == "mlx":
        from backend_service.helpers.hf_cache_paths import _hf_repo_snapshot_dir

        return _hf_repo_snapshot_dir(KOKORO_MLX_REPO) is not None
    from backend_service import voice_kokoro_onnx

    return voice_kokoro_onnx.is_installed()


def download_kokoro(lane_name: str) -> None:
    """Fetch the Kokoro quick voices for ``lane_name`` (the install job, when the add-on is ticked)."""
    if lane_name == "mlx":
        from huggingface_hub import snapshot_download

        snapshot_download(KOKORO_MLX_REPO)
        return
    from backend_service import voice_kokoro_onnx

    if not voice_kokoro_onnx.is_installed():
        voice_kokoro_onnx._download_worker()
        state = voice_kokoro_onnx.download_status()
        if state.get("state") == "failed":
            raise RuntimeError(f"Kokoro voice files: {state.get('error')}")


def worker_env() -> dict[str, str]:
    """Environment for the voice worker and the install commands."""
    from backend_service.inference._utils import _isolated_child_env

    extra: dict[str, str] = {"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    if platform.system() == "Linux":
        # ctranslate2 loads cuBLAS / cuDNN with dlopen; point it at the pip copies.
        lib_dirs = [str(p) for p in VOICE_VENV_DIR.glob("lib/python3*/site-packages/nvidia/*/lib")]
        if lib_dirs:
            current = os.environ.get("LD_LIBRARY_PATH", "")
            extra["LD_LIBRARY_PATH"] = os.pathsep.join([*lib_dirs, current] if current else lib_dirs)
    return _isolated_child_env(extra)


# ---------------------------------------------------------------------------
# Install job
# ---------------------------------------------------------------------------

@dataclass
class _Job(PackInstallJob):
    PHASES = {
        "preflight": "Checking this machine",
        "creating-venv": "Creating the voice environment",
        "installing": "Installing speech packages",
        "downloading-voice": "Downloading the voice models",
        "verifying": "Checking the install",
    }

    extras: list[str] = field(default_factory=list)
    waiting: bool = False  # inside a step, for speech or a transcript to finish: it can take longer than the install

    def to_dict(self) -> dict[str, Any]:
        state = {**super().to_dict(), "extras": list(self.extras)}
        if self.waiting:
            state.update(phase="waiting", phaseLabel="Waiting for speech or a transcript to finish. A long transcript "
                                                     "can take many minutes.")
        return state


_JOB = _Job()
_JOB_LOCK = threading.Lock()


def job_status() -> dict[str, Any]:
    return _JOB.to_dict()


def start_install(extras: list[str] | None = None) -> dict[str, Any]:
    wanted = sorted({name for name in (extras or []) if name in EXTRAS} | set(installed_extras()))
    with _JOB_LOCK:
        if not _JOB.running:
            _JOB.start(_run_install, wanted, extras=wanted)
        return _JOB.to_dict()


def cancel_install() -> dict[str, Any]:
    return _JOB.stop()


def _run(command: list[str]) -> None:
    _JOB.run(command, worker_env())


def _end_worker_with_old_packages() -> None:
    from backend_service import voice_client  # noqa: PLC0415 - it imports this module

    _JOB.waiting = voice_client.worker_busy()
    try:
        _stop_worker_with_old_packages(_JOB.cancel)
    finally:
        _JOB.waiting = False


def _run_install(extras: list[str]) -> None:
    lane_name = lane()
    with _JOB.steps():
        if sys.version_info < (3, 10):
            raise RuntimeError("The voice runtime needs Python 3.10 or newer.")
        free_gb = shutil.disk_usage(Path.home()).free / 1e9
        if free_gb < 4:
            raise RuntimeError(f"Only {free_gb:.1f} GB free; the voice runtime needs about 4 GB.")

        _JOB.enter("creating-venv")
        if VOICE_VENV_DIR.exists() and not venv_python().exists():
            if os.environ.get("CHAOSENGINE_VOICE_VENV") and any(VOICE_VENV_DIR.iterdir()) and not (VOICE_VENV_DIR / "pyvenv.cfg").is_file():
                # A folder the user named may hold other files: never delete those.
                raise RuntimeError(f"{VOICE_VENV_DIR} is not empty and is not a Python environment, so it was left "
                                   "alone. Point CHAOSENGINE_VOICE_VENV at a new or empty folder.")
            shutil.rmtree(VOICE_VENV_DIR, ignore_errors=True)  # a broken earlier attempt
        if not venv_python().exists():
            _run([_base_python(), "-m", "venv", str(VOICE_VENV_DIR)])
        _run([str(venv_python()), "-m", "pip", "install", "--upgrade", "--quiet", "pip"])

        _JOB.enter("installing")
        _run([str(venv_python()), "-m", "pip", "install", "--upgrade", *packages_for(lane_name, extras)])
        if "speech-gpu" in extras and lane_name == "portable":
            ok, why = speech_gpu_supported()
            if not ok:
                raise RuntimeError(why)
            for command in speech_gpu_commands(str(venv_python())):
                _run(command)
        if "stt-gpu" in extras and lane_name == "portable":
            from backend_service import voice_env_asr  # noqa: PLC0415 - it imports this module

            ok, why = speech_gpu_supported()
            if not ok:
                raise RuntimeError(why.replace("speech GPU add-on", "speech-to-text GPU add-on"))
            # Windows keeps a running ASR worker's .pyd files locked, so an update of asr-site failed (RTX 4090 run).
            _end_worker_with_old_packages()
            for command in voice_env_asr.stt_gpu_commands(str(venv_python())):
                _run(command)

        _end_worker_with_old_packages()

        _JOB.enter("downloading-voice")
        if "kokoro" in extras:
            download_kokoro(lane_name)
        from huggingface_hub import hf_hub_download

        hf_hub_download(VAD_REPO, VAD_FILE, revision=VAD_REVISION)
        for repo, revision, filename in DIARIZE_FILES.values():
            hf_hub_download(repo, filename, revision=revision)

        _JOB.enter("verifying")
        modules = ", ".join(_VERIFY_IMPORTS[lane_name])
        calls = _VERIFY_CALLS.get(lane_name, "")
        _run([str(venv_python()), "-I", "-c", f"import {modules}; {calls}print('voice pack ok')"])

        _MARKER.write_text(
            json.dumps(
                {
                    "schema": _SCHEMA,
                    "lane": lane_name,
                    "extras": extras,
                    "python": ".".join(map(str, sys.version_info[:3])),
                    "installedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "cuda": lane_name == "portable" and voice_uses_cuda(),
                    "features": FEATURES,
                }
            ),
            encoding="utf-8",
        )
        _JOB.finish("Voice runtime installed.")
