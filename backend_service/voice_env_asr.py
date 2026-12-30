"""The speech-to-text GPU add-on (``stt-gpu``): what it installs into the voice venv and how its worker starts.

Qwen3-ASR, Parakeet TDT v3, Nemotron 3.5 ASR, Granite Speech 5.0, Cohere Transcribe 2 and Nemotron 3.5 Transcribe run
natively in Transformers 5.27 (``voice_worker_asr``). The speech GPU add-on pins Transformers 5.2 and safetensors 0.5.3 for
Chatterbox, and 5.25 needs newer tokenizers, safetensors and huggingface-hub, so, as for Qwen3-TTS, this add-on's
Transformers goes into its own folder inside the voice venv (``asr-site``, ``--no-deps``) and only the ASR worker puts
it first on ``PYTHONPATH``. PyTorch (the same CUDA 12.8 build as the speech GPU add-on, shared when both are ticked) and
its torchaudio (Granite's feature extractor) go into the venv itself. numpy, tqdm, pyyaml, packaging, filelock and
huggingface-hub's own dependencies (httpx2 and the rest) come from the base voice pack. All Apache-2.0 except regex (Apache-2.0 AND CNRI-Python), torch and psutil (BSD-3-Clause).
"""

from __future__ import annotations

from pathlib import Path

from backend_service import voice_env

# Checked on the RTX 4090 runs (5.23.0 on 2026-11-19, 5.24.0 on 2026-11-23, 5.24.1 on 2026-11-30, 5.25.1 on 2026-12-03, 5.26.0 on 2026-12-07,
# 5.27.1 on 2026-12-14; Cohere Transcribe 2 needs 5.27). transformers 5.27.1 requires tokenizers
# >=0.23.1,<0.24, safetensors >=0.8, regex >=2025.10.22 and huggingface-hub >=2.4,<3 (refused at import below it).
# huggingface-hub is here because the venv's own drops to 1.33 once the speech GPU add-on's Transformers 5.2 has pulled
# it below 2.0 (its httpx2 stays in the venv from the base pack, which has had hub 2.x since the voice pack began). accelerate (and its psutil, BSD-3-Clause) because Transformers
# 5.23 refuses ``device_map`` without it (the RTX 4090 run: every load failed until it was added).
ASR_SITE_PACKAGES = [
    "transformers==5.27.1", "tokenizers==0.23.3", "safetensors==0.8.0", "regex==2026.11.19", "accelerate==1.16.0",
    "psutil==7.2.2", "huggingface-hub==2.5.0",
]
_ASR_SITE_CHECK = (
    "import sys; sys.path.insert(0, {site!r}); import transformers, torch, torchaudio, accelerate; "
    "assert transformers.__version__ == '5.27.1', transformers.__version__; "
    "from transformers import AutoModelForMultimodalLM, AutoModelForTDT, AutoModelForRNNT; "
    "assert torch.cuda.is_available(), 'PyTorch cannot see the NVIDIA GPU'; print('asr ok')"
)


def asr_site_dir() -> Path:
    """Where the add-on's Transformers lives: inside the voice venv, so removing the venv or the add-on removes it."""
    return voice_env.VOICE_VENV_DIR / "asr-site"


def asr_site_installed() -> bool:
    site = asr_site_dir()
    return (site / "transformers").is_dir() and any(site.glob("transformers-5.27.1*"))


def stt_gpu_installed() -> bool:
    return voice_env.is_installed() and "stt-gpu" in voice_env.installed_extras() and asr_site_installed()


def stt_gpu_outdated() -> bool:
    """The add-on is in, but with an earlier app version's Transformers: its dictation models stay hidden until the
    voice runtime's update puts the pinned one in, so that update has to be offered."""
    return (voice_env.is_installed() and "stt-gpu" in voice_env.installed_extras() and not asr_site_installed()
            and voice_env.speech_gpu_supported()[0])


def stt_gpu_ready() -> bool:
    """The add-on is installed and this machine can run it (an NVIDIA GPU on Windows or Linux x86-64)."""
    return stt_gpu_installed() and voice_env.speech_gpu_supported()[0]


def asr_worker_env() -> dict[str, str]:
    """Environment of the ASR worker: the add-on's Transformers first on the import path, never the backend's own
    ``PYTHONPATH`` (another torch and Transformers). Offline: models load from the snapshots the app downloaded.
    ``USE_HUB_KERNELS=NO``: Transformers 5.25 turns Hub kernels on by default, which needs the ``kernels`` package and
    fetches compiled code from the Hub; every load failed without it (RTX 4090 run), and with it off the output is
    the same as on 5.24.1."""
    return {"PYTHONPATH": str(asr_site_dir()), "HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "NO"}


def stt_gpu_commands(python: str) -> list[list[str]]:
    """The add-on's install commands, in order, then an import check that also asks PyTorch for the GPU."""
    pip = [python, "-m", "pip", "install"]
    return [
        [*pip, *voice_env.SPEECH_GPU_TORCH, "--index-url", voice_env.SPEECH_GPU_TORCH_INDEX],
        [*pip, "--target", str(asr_site_dir()), "--no-deps", "--upgrade", *ASR_SITE_PACKAGES],
        [python, "-I", "-c", _ASR_SITE_CHECK.format(site=str(asr_site_dir()))],
    ]
