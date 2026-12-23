"""What an MLX worker process leaves out when it imports transformers.

mlx-lm takes only the tokenizer from transformers. Where PyTorch is installed (for pictures, or in a developer's
.venv) that import also brings PyTorch and transformers' own text generation, which brings scikit-learn, scipy and
pandas: most of the time before an MLX model starts to load, and nothing an MLX text model uses.

transformers has no switch for it (5.20.2: ``is_torch_available`` looks whether the package can be found). But it
looks once and keeps the answer. So the packages are out of sight only while it looks: transformers goes on as if they
were not installed, and everything else in the process, a tokenizer's own code too, can import them as before.

Only in a process that is the worker's own (``mlx_worker.main`` sets ``own_process``), and only on a Mac.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

from backend_service import mlx_worker_io
from backend_service.mlx_models import _VLM_ONLY_MODEL_TYPES

own_process = False
_torch_left_out = False
_keep_torch = False
_AGAIN = "CHAOSENGINE_MLX_LOAD_AGAIN"  # the load that a worker started again for, see ``start_again``


def import_transformers(*, torch: bool) -> None:
    """Import transformers ahead of mlx-lm or mlx-vlm, without scikit-learn (it serves only transformers' own
    generation) and, unless ``torch``, without PyTorch. It says nothing when the import fails: the next one will."""
    global _torch_left_out
    if torch and _torch_left_out:
        raise RuntimeError("This model needs PyTorch, and this worker has loaded transformers without it.")
    if not own_process or sys.platform != "darwin" or "transformers" in sys.modules:
        return
    names = ["sklearn"] if torch or _keep_torch else ["torch", "sklearn"]
    names = [name for name in names if name not in sys.modules and importlib.util.find_spec(name)]
    if not names:
        return
    # As mlx-lm does. "PyTorch was not found" on stderr would be shown as the reason when the worker is killed.
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    sys.modules.update(dict.fromkeys(names))  # None: ``find_spec`` finds nothing, ``import`` fails
    try:
        from transformers.utils import import_utils

        for name in names:
            getattr(import_utils, f"is_{name}_available")()
    except Exception:
        pass
    finally:
        for name in names:
            sys.modules.pop(name, None)
    _torch_left_out = "torch" in names


def needs_torch(model_path: str) -> bool:
    """Whether this checkpoint gets PyTorch from the start: it may load through mlx-vlm, whose picture processors rest
    on it, or its tokenizer has code of its own, which nobody has read."""

    def read(name: str) -> dict[str, Any]:
        try:
            content = json.loads((Path(model_path) / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return content if isinstance(content, dict) else {}

    return read("config.json").get("model_type") in _VLM_ONLY_MODEL_TYPES or "auto_map" in read("tokenizer_config.json")


def start_again(request: Any, exc: Exception) -> None:
    """After a load that may have failed for want of PyTorch: become a fresh worker that does it with PyTorch, in the
    same process and on the same pipes. Returns when that is no cure. What was read from stdin and not yet handled is
    lost: the app writes one request at a time."""
    if not (_torch_left_out and isinstance(request, dict) and request.get("op") == "load_model" and _wants_torch(exc)):
        return
    mlx_worker_io.emit_progress("loading", 60.0, "Loading again with PyTorch")
    os.environ[_AGAIN] = json.dumps(request)
    os.dup2(mlx_worker_io._JSON_OUT.fileno(), 1)  # ``main`` takes it from there again
    os.execv(sys.executable, sys.orig_argv)


def load_to_repeat() -> dict[str, Any] | None:
    """In a worker that was started again: the load it was started for."""
    global _keep_torch
    request = os.environ.pop(_AGAIN, None)
    _keep_torch = request is not None
    return json.loads(request) if request else None


def _wants_torch(exc: BaseException | None) -> bool:
    """The error, or one behind it, names PyTorch or comes out of transformers (a checkpoint's own code included)."""
    while exc is not None:
        modules = (frame.f_globals.get("__name__") or "" for frame, _ in traceback.walk_tb(exc.__traceback__))
        if "torch" in str(exc).lower() or any(name.startswith("transformers") for name in modules):
            return True
        exc = exc.__cause__ or exc.__context__
    return False
