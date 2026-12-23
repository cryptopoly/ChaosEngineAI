"""Device + Python interpreter detection for the image runtime.

Small helpers used by the engine to pick where to run, the seed of a
batch's first picture, + diagnose common Windows-CUDA install gotchas:

- ``_resolve_image_python`` — locate the python interpreter the
  embedded venv uses (or whichever is in PATH). Used by setup probes.
- ``_guess_expected_device`` — predict torch's device WITHOUT importing
  torch. Importing torch here would lock torch/lib/*.dll on Windows
  and block ``/api/setup/install-gpu-bundle``; ``find_spec`` +
  ``nvidia-smi`` are free.
- ``_windows_cuda_unavailable_message`` — translate a missing
  ``torch.cuda`` (or ``torch.cuda.is_available()`` returning False) on
  a Windows host with an NVIDIA card into the actionable "Install CUDA
  torch" message.

Extracted from ``image_runtime.py`` as part of the v0.8.0 refactor.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import re
import secrets
from pathlib import Path
from typing import Any

from backend_service.helpers.gpu import nvidia_gpu_present as _nvidia_gpu_present


MAX_IMAGE_SEED = 2147483647


def _resolve_base_seed(seed: int | None) -> int:
    if seed is not None:
        return seed
    return secrets.randbelow(MAX_IMAGE_SEED + 1)


def _resolve_image_python(workspace_root: Path) -> str:
    override = os.getenv("CHAOSENGINE_MLX_PYTHON")
    if override:
        return override
    candidate = workspace_root / ".venv" / "bin" / "python"
    if candidate.exists():
        return str(candidate)
    return os.getenv("PYTHON", "python3")


def _guess_expected_device() -> str | None:
    """Best-effort prediction of what device diffusers will bind to on
    the next Generate click, computed WITHOUT importing torch.

    Importing torch here would lock torch/lib/*.dll in the backend
    process and block /api/setup/install-gpu-bundle on Windows (same
    trap we hit before). find_spec + nvidia_gpu_present are free.
    Returns ``None`` when torch isn't installed — caller surfaces
    the probe's ``missingDependencies`` list instead.

    Predicted device is provisional; the actual device used at
    generate time is what ``_detect_device`` decides once torch is
    imported. Mismatch is rare (driver missing, torch was CPU-only)
    and gets corrected in ``device`` once a model is loaded.
    """
    if importlib.util.find_spec("torch") is None:
        return None
    if _nvidia_gpu_present():
        return "cuda"
    if platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64"):
        return "mps"
    return "cpu"


# The names diffusers and transformers open in a part's folder: the plain weights, in one file or in shards. A download also
# holds copies nothing here opens (``.fp16``, ``non_ema``, OpenVINO, the whole model in one file at the top).
_PART_WEIGHTS = re.compile(r"(diffusion_pytorch_model|model|pytorch_model)(-\d+-of-\d+)?\.(safetensors|bin)")
_FLOAT_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1}
_HEADER_MAX_BYTES = 100_000_000  # the format's own limit
_LOADED_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}


def _loaded_parts(root: Path) -> list[Path]:
    """The folders of a snapshot that its pipeline loads, from its index; every folder when there is no index to read."""
    for name in ("model_index.json", "modular_model_index.json"):
        try:
            index = json.loads((root / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        return [root / part for part, source in index.items() if isinstance(source, list) and source and source[0]]
    return [path for path in root.iterdir() if path.is_dir()]


def _opened_files(part: Path) -> list[Path]:
    """The weight files the loader opens in one part: safetensors when there are any, else PyTorch files; the shards when
    the same weights are there in one file too."""
    found = [path for path in part.iterdir() if _PART_WEIGHTS.fullmatch(path.name)] if part.is_dir() else []
    found = [path for path in found if path.suffix == ".safetensors"] or found
    return [path for path in found if "-of-" in path.name] or found


def _held_bytes(path: Path, dtype: str) -> float:
    """What one weight file takes in RAM when its numbers are loaded as ``dtype``, from the types in its header. A file
    without a readable header counts as half precision."""
    wanted = _LOADED_BYTES.get(dtype, 4)
    try:
        with path.open("rb") as handle:
            length = int.from_bytes(handle.read(8), "little") if path.suffix == ".safetensors" else 0
            head = json.loads(handle.read(length if length <= _HEADER_MAX_BYTES else 0))
        total = 0.0
        for name, tensor in head.items():
            if name != "__metadata__":
                size = tensor["data_offsets"][1] - tensor["data_offsets"][0]
                own = _FLOAT_BYTES.get(tensor["dtype"])
                total += size * wanted / own if own else size
        return total
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return path.stat().st_size * wanted / 2


def cpu_held_gb(root: Path, precision: dict[str, str] | None = None, *, transformer_file: Path | None = None) -> float:
    """What the weights of a pipeline take in RAM on the processor, in GB (2^30 bytes).

    Only the files its loader opens count, each at the precision it is loaded in: ``precision`` is part folder to dtype
    name with ``default`` for the rest, from the loader itself (full precision without one). ``transformer_file`` is a
    GGUF that is loaded in place of the snapshot's own transformer and stays as it is on disk. A LoRA is left to the
    reserve of ``cpu_load_refusal``: it is let go before the picture's work starts.
    """
    precision = precision or {}
    total = 0.0
    try:
        for part in _loaded_parts(root):
            if transformer_file is None or part.name != "transformer":
                dtype = precision.get(part.name) or precision.get("default") or "float32"
                total += sum(_held_bytes(path, dtype) for path in _opened_files(part))
        if transformer_file is not None:
            total += transformer_file.stat().st_size
    except OSError:
        pass
    return total / (1024 ** 3)


CPU_LOAD_SHARE = 0.9  # of the free memory that a model's weights may take on the processor


def cpu_load_refusal(needed_gb: float, available_gb: float, nvidia_present: bool) -> str | None:
    """Refuse a CPU image load that cannot fit in RAM (``cpu_held_gb``), instead of letting the kernel kill the backend.
    The message says the free memory it asks for, the tenth that stays free included."""
    if needed_gb <= available_gb * CPU_LOAD_SHARE:
        return None
    hint = (
        " An NVIDIA GPU is present but torch has no CUDA support: "
        "click Install CUDA torch under Settings > Diagnostics, then Restart Backend."
        if nvidia_present
        else " Pick a smaller or quantised variant, or use a machine with a GPU."
    )
    return (
        f"This model needs about {needed_gb / CPU_LOAD_SHARE:.1f} GB of free RAM to load on the CPU and only "
        f"{available_gb:.1f} GB is free.{hint}"
    )


def cpu_load_say(needed_gb: float, available_gb: float) -> dict[str, Any]:
    """The same for the app's own languages (``memory_gate.say``)."""
    from backend_service.helpers.memory_gate import say

    return say("modelFree", need=needed_gb / CPU_LOAD_SHARE, free=available_gb)


class CpuLoadRefused(RuntimeError):
    """``cpu_load_refusal`` stopped a picture's load; ``say`` is the same for the app's own languages."""

    def __init__(self, message: str, say: dict[str, Any]) -> None:
        super().__init__(message)
        self.say = say


def _windows_cuda_unavailable_message(torch: Any) -> str | None:
    if platform.system() != "Windows" or not _nvidia_gpu_present():
        return None
    cuda_module = getattr(torch, "cuda", None)
    if cuda_module is None:
        return (
            "CUDA torch is unavailable on this Windows NVIDIA host: torch imports "
            "but has no torch.cuda module. Click Install CUDA torch under "
            "Settings > Diagnostics, then Restart Backend."
        )
    try:
        cuda_available = bool(getattr(cuda_module, "is_available", lambda: False)())
    except Exception as exc:
        return (
            "CUDA torch is unavailable on this Windows NVIDIA host: "
            f"torch.cuda.is_available failed ({type(exc).__name__}: {exc}). "
            "Click Install CUDA torch under Settings > Diagnostics, then Restart Backend."
        )
    if not cuda_available:
        return (
            "CUDA torch is unavailable on this Windows NVIDIA host. "
            "Click Install CUDA torch under Settings > Diagnostics, then Restart Backend."
        )
    return None
