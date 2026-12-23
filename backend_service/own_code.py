"""A model folder can bring Python code of its own. The app never runs it and never asks about it.

transformers asks "Do you wish to run the custom code?" on stdin when its caller did not say. In the MLX worker stdin is
the request pipe, which another thread reads, so the load never ended. And the picture processors of mlx-vlm 0.8.4 say
yes by themselves unless they are told no: such code ran without a question.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


class OwnCodeRefused(ValueError):
    """A ``ValueError``, as transformers raises: its callers go on without the code where they can."""

    def __init__(self) -> None:
        super().__init__(
            "This model only loads with program code from its own folder, and the app does not run code that comes with "
            "a model. Choose another build of this model, for example a GGUF version."
        )


_resolve: Any = None  # transformers' own function, which decides or asks


def refuse() -> None:
    """For the rest of this process, once mlx-lm or mlx-vlm is imported: transformers hears "no", whoever says yes.

    Some processors of mlx-vlm 0.8.4 say yes in their own code (Inkling), others pass on that nothing was said (Muse).
    """
    global _resolve
    current = getattr(sys.modules.get("transformers.dynamic_module_utils"), "resolve_trust_remote_code", None)
    if current is None or current is _say_no:
        return
    _resolve = current
    for name, module in list(sys.modules.items()):  # the Auto classes hold it by name
        if name.startswith("transformers.") and module and vars(module).get("resolve_trust_remote_code") is _resolve:
            module.resolve_trust_remote_code = _say_no  # type: ignore[attr-defined]


def _say_no(_trust_remote_code: Any, *args: Any, **kwargs: Any) -> Any:
    return _resolve(False, *args, **kwargs)


def was_wanted(error: BaseException | str | None) -> bool:
    """Whether a load failed for want of the code: transformers, mlx-lm and mlx-vlm all name the switch to allow it."""
    while isinstance(error, BaseException):
        if isinstance(error, OwnCodeRefused) or was_wanted(str(error)):
            return True
        error = error.__cause__ or error.__context__
    return any(switch in (error or "") for switch in ("trust_remote_code=True", "--trust-remote-code"))


def check_tokenizer(model_path: str) -> None:
    """Raises when only its own code can make the tokenizer: found here, before gigabytes of weights are read."""
    try:
        config = json.loads((Path(model_path) / "tokenizer_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(config, dict) and "auto_map" in config:
        load_tokenizer(model_path)


def load_tokenizer(model_path: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
